
"""Process-isolated PDF extraction adapter.

The worker starts without the PDF. Process.start() writes the process arguments to
a pipe and cannot time out, so on Windows a large argument blocks forever if the
worker dies during startup. A helper thread sends the content afterwards instead,
while the caller waits for the result, the worker's exit or the deadline.
"""

import json
import multiprocessing as mp

from dataclasses import asdict
from io import BytesIO
from math import isfinite
from multiprocessing.connection import Connection, wait
from queue import Empty, Queue
from threading import Thread
from time import monotonic
from typing import BinaryIO

from app.adapters.pdf import (
    MAX_PDF_BYTES,
    PdfPlumberParser,
    _read_pdf_bytes,
)

from app.domain import (
    Page,
    Role,
    SourceDocument,
    InvalidPdfError,
    PdfLimitExceededError,
    UnusablePdfError,
)


PDF_TIMEOUT_SECONDS = 15.0
MAX_IPC_BYTES = 256 * 1024

EXPECTED_ERRORS = {
    "InvalidPdfError": InvalidPdfError,
    "PdfLimitExceededError": PdfLimitExceededError,
    "UnusablePdfError": UnusablePdfError,
}


def _parse_worker(
    sender: Connection,
    content_receiver: Connection,
    role: Role,
) -> None:

    try:
        content = content_receiver.recv_bytes(MAX_PDF_BYTES)

        try:
            document = PdfPlumberParser().extract(
                BytesIO(content), role
            )

            result = {
                "document": asdict(document)
            }

        except (
            InvalidPdfError,
            PdfLimitExceededError,
            UnusablePdfError,
        ) as exc:

            result = {
                "error": type(exc).__name__,
                "message": str(exc),
            }

        payload = json.dumps(
            result,
            ensure_ascii=False
        ).encode("utf-8")

        if len(payload) > MAX_IPC_BYTES:
            raise RuntimeError(
                "Worker result exceeds IPC limit."
            )

        sender.send_bytes(payload)

    except Exception:
        raise SystemExit(1) from None

    finally:
        sender.close()


def _send_content(
    content_sender: Connection,
    content: bytes,
) -> None:

    try:
        content_sender.send_bytes(content)

    except OSError:
        # The worker exited or the caller gave up; extract() reports the failure.
        pass


def _stop_content_writer(
    writer: Thread,
    content_sender: Connection,
) -> None:
    """Call only after the worker has exited, which normally ends the write."""

    writer.join(timeout=0.5)

    # If a Windows worker died before taking over its pipe handle, this process
    # still holds a duplicate, so the write is pending. close() cancels it.
    content_sender.close()
    writer.join(timeout=2)

    if writer.is_alive():
        raise RuntimeError(
            "IPC writer cleanup failed."
        )


def _receive_result(
    receiver: Connection,
    inbox: Queue,
) -> None:

    try:
        payload = receiver.recv_bytes(MAX_IPC_BYTES)
        inbox.put(payload)

    except (EOFError, OSError):
        inbox.put(None)

    finally:
        receiver.close()


def _remaining_time(deadline: float) -> float:

    remaining = deadline - monotonic()

    if remaining <= 0:
        raise UnusablePdfError(
            "PDF processing timed out."
        )

    return remaining


def _cleanup_process(process) -> None:

    if process.pid is not None:

        if process.is_alive():
            process.terminate()

        process.join(timeout=2)

        if process.is_alive():
            process.kill()
            process.join(timeout=2)

        if process.is_alive():
            raise RuntimeError(
                "PDF worker cleanup failed."
            )

    process.close()


def _decode_result(
    payload: bytes,
    role: Role,
) -> SourceDocument:

    try:
        result = json.loads(payload)

        if "error" in result:
            error_class = EXPECTED_ERRORS[result["error"]]
            raise error_class(result["message"])

        data = result["document"]

        if data["role"] != role:
            raise ValueError("Unexpected document role.")

        return SourceDocument(
            role=role,
            pages=tuple(
                Page(**page)
                for page in data["pages"]
            ),
            sha256=data["sha256"],
            parser_version=data["parser_version"],
        )

    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "Invalid PDF worker response."
        ) from exc


class IsolatedPdfParser:

    def __init__(
        self,
        timeout_seconds: float = PDF_TIMEOUT_SECONDS,
    ) -> None:

        if (
            not isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError(
                "Timeout must be finite and positive."
            )

        self.timeout_seconds = timeout_seconds

    def extract(
        self,
        stream: BinaryIO,
        role: Role,
    ) -> SourceDocument:

        content = _read_pdf_bytes(stream)

        deadline = monotonic() + self.timeout_seconds

        ctx = mp.get_context("spawn")

        receiver, sender = ctx.Pipe(duplex=False)
        content_receiver, content_sender = ctx.Pipe(duplex=False)

        inbox = Queue(maxsize=1)

        process = ctx.Process(
            target=_parse_worker,
            args=(sender, content_receiver, role),
        )

        reader = Thread(
            target=_receive_result,
            args=(receiver, inbox),
            daemon=True,
        )

        writer = Thread(
            target=_send_content,
            args=(content_sender, content),
            daemon=True,
        )

        reader_started = False
        writer_started = False

        try:
            process.start()
            sender.close()
            content_receiver.close()

            writer.start()
            writer_started = True

            # Watch the process too: after a startup failure the result pipe
            # may never report end of file on Windows.
            if not wait(
                [receiver, process.sentinel],
                timeout=_remaining_time(deadline),
            ):
                raise UnusablePdfError(
                    "PDF processing timed out."
                )

            if not wait([receiver], timeout=0):
                raise RuntimeError(
                    "PDF worker failed."
                )

            reader.start()
            reader_started = True

            try:
                payload = inbox.get(
                    timeout=_remaining_time(deadline)
                )

            except Empty as exc:
                raise UnusablePdfError(
                    "PDF processing timed out."
                ) from exc

            process.join(
                timeout=_remaining_time(deadline)
            )

            if process.is_alive():
                raise UnusablePdfError(
                    "PDF processing timed out."
                )

            _remaining_time(deadline)

            if process.exitcode != 0 or payload is None:
                raise RuntimeError(
                    "PDF worker failed."
                )

            document = _decode_result(payload, role)

            _remaining_time(deadline)

            return document

        finally:
            sender.close()
            content_receiver.close()

            try:
                _cleanup_process(process)

            finally:
                try:
                    if writer_started:
                        _stop_content_writer(writer, content_sender)
                    else:
                        content_sender.close()

                finally:
                    if reader_started:
                        reader.join(timeout=2)

                        if reader.is_alive():
                            raise RuntimeError(
                                "IPC reader cleanup failed."
                            )
                    else:
                        receiver.close()
