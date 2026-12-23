"""Bounded in-memory multipart extraction using python-multipart callbacks.

No framework temporary upload spool is needed for these small local profiles.
The ASGI middleware checks total bytes before invoking this parser.
"""
import re
from contextlib import ExitStack
from io import BytesIO

from python_multipart.multipart import MultipartParser, parse_options_header
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import FormData, UploadFile

from app.domain import (
    ContextAlreadyExistsError, ContextLimitExceededError, InvalidPdfError,
    PdfLimitExceededError, StoreUnavailableError, UnusablePdfError,
)
from app.http_policy import ApiError, MAX_UPLOAD_BODY

MAX_FILE_BYTES = 5 * 1024 * 1024
BOUNDARY = re.compile(rb"[0-9A-Za-z'()+_,./:=? -]{1,70}")


def create_from_multipart(service, content_type: str, body: bytes):
    if len(body) > MAX_UPLOAD_BODY:
        raise ApiError("LIMIT_EXCEEDED")
    media, params = parse_options_header(content_type)
    if media.lower() != b"multipart/form-data":
        raise ApiError("UNSUPPORTED_MEDIA_TYPE")
    boundary = params.get(b"boundary", b"")
    if not BOUNDARY.fullmatch(boundary) or boundary.endswith(b" "):
        raise ApiError("INVALID_PDF")
    items = []
    ended = False
    field, value = bytearray(), bytearray()
    headers = {}
    current = None
    name = None
    with ExitStack() as cleanup:
        def part_begin():
            nonlocal current, name
            headers.clear()
            field.clear()
            value.clear()
            current, name = None, None
            if len(items) >= 2:
                raise ApiError("INVALID_REQUEST")

        def header_field(data, start, end):
            field.extend(data[start:end])

        def header_value(data, start, end):
            value.extend(data[start:end])

        def header_end():
            key = bytes(field).lower()
            if key in headers:
                raise ApiError("INVALID_PDF")
            headers[key] = bytes(value)
            field.clear()
            value.clear()

        def headers_finished():
            nonlocal current, name
            disposition, opts = parse_options_header(headers.get(b"content-disposition"))
            if disposition.lower() != b"form-data" or b"name" not in opts:
                raise ApiError("INVALID_PDF")
            raw_name = opts[b"name"]
            if raw_name not in (b"sender", b"receiver") or b"filename" not in opts:
                raise ApiError("INVALID_REQUEST")
            name = raw_name.decode("ascii")
            if any(key == name for key, _ in items):
                raise ApiError("INVALID_REQUEST")
            if headers.get(b"content-transfer-encoding", b"binary").lower() not in (b"binary", b"8bit"):
                raise ApiError("INVALID_PDF")
            # Filenames and declared file MIME types are not evidence of valid PDF bytes.
            current = cleanup.enter_context(BytesIO())

        def part_data(data, start, end):
            if current is None:
                raise ApiError("INVALID_PDF")
            if current.tell() + end - start > MAX_FILE_BYTES:
                raise ApiError("LIMIT_EXCEEDED")
            current.write(data[start:end])

        def part_end():
            if current is None:
                raise ApiError("INVALID_PDF")
            size = current.tell()
            current.seek(0)
            items.append((name, UploadFile(file=current, size=size)))

        def finish():
            nonlocal ended
            ended = True

        parser = MultipartParser(boundary, {
            "on_part_begin": part_begin,
            "on_header_field": header_field,
            "on_header_value": header_value,
            "on_header_end": header_end,
            "on_headers_finished": headers_finished,
            "on_part_data": part_data,
            "on_part_end": part_end,
            "on_end": finish,
        }, max_header_count=8, max_header_size=4224)
        try:
            for offset in range(0, len(body), 65536):
                parser.write(body[offset:offset+65536])
            parser.finalize()
        except MultipartParseError as exc:
            raise ApiError("INVALID_PDF") from exc
        if not ended:  # finalize() alone does not detect truncated multipart in tested SDK.
            raise ApiError("INVALID_PDF")
        form = FormData(items)
        if len(form.multi_items()) != 2 or any(len(form.getlist(role)) != 1 for role in ("sender", "receiver")):
            raise ApiError("INVALID_REQUEST")
        try:
            return service.create_context(form["sender"].file, form["receiver"].file)
        except InvalidPdfError as exc:
            raise ApiError("INVALID_PDF") from exc
        except (PdfLimitExceededError, ContextLimitExceededError) as exc:
            raise ApiError("LIMIT_EXCEEDED") from exc
        except UnusablePdfError as exc:
            raise ApiError("UNUSABLE_PDF") from exc
        except StoreUnavailableError as exc:
            raise ApiError("STORE_UNAVAILABLE") from exc
        except ContextAlreadyExistsError as exc:
            # A server-generated ID collision is not a client request defect.
            raise ApiError("INTERNAL_ERROR") from exc


def process_upload(slot, service, content_type, body):
    """The worker owns this lock until extraction and storage really finish."""
    if not slot.acquire(blocking=False):
        raise ApiError("BUSY")
    try:
        return create_from_multipart(service, content_type, body)
    finally:
        slot.release()
