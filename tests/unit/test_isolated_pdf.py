"""Spawn/IPC integration tests. Use only synthetic inputs."""

import multiprocessing as mp
import os
import struct
import subprocess
import sys
import time
from functools import partial
from io import BytesIO
from pathlib import Path
from threading import Thread

import pytest

import app.adapters.isolated_pdf as isolated
from app.adapters.pdf import MAX_PDF_BYTES, PdfPlumberParser
from app.domain import InvalidPdfError, PdfLimitExceededError, UnusablePdfError

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdf"


@pytest.fixture(autouse=True)
def check_cleanup(monkeypatch):
    """Check that our reader threads and child processes are not left alive."""
    previous_pids = {child.pid for child in mp.active_children()}
    readers = []

    def track_thread(*args, **kwargs):
        reader = Thread(*args, **kwargs)
        readers.append(reader)
        return reader

    monkeypatch.setattr(isolated, "Thread", track_thread)
    yield
    assert all(not reader.is_alive() for reader in readers)
    assert {child.pid for child in mp.active_children()} <= previous_pids


def _content(filename):
    return (FIXTURES / filename).read_bytes()


@pytest.mark.parametrize("filename,role", [
    ("plain.pdf", "sender"),
    ("multi.pdf", "receiver"),
    ("chars_50000.pdf", "sender"),
])
def test_isolated_matches_direct(filename, role):
    content = _content(filename)
    expected = PdfPlumberParser().extract(BytesIO(content), role)
    actual = isolated.IsolatedPdfParser().extract(BytesIO(content), role)
    assert actual == expected


@pytest.mark.parametrize("filename,error,match", [
    ("password.pdf", InvalidPdfError, "malformed or encrypted"),
    ("encrypted_open.pdf", InvalidPdfError, "Encrypted PDFs"),
    ("blank.pdf", UnusablePdfError, "insufficient readable text"),
    ("image_only.pdf", UnusablePdfError, "insufficient readable text"),
    ("pages_21.pdf", PdfLimitExceededError, "page count"),
    ("chars_50001.pdf", PdfLimitExceededError, "character count"),
])
def test_worker_error_transfer(filename, error, match):
    with pytest.raises(error, match=match):
        isolated.IsolatedPdfParser().extract(BytesIO(_content(filename)), "sender")


@pytest.mark.parametrize("content,error", [
    (b"", InvalidPdfError),
    (b"x" * (MAX_PDF_BYTES + 1), PdfLimitExceededError),
], ids=["empty", "oversized"])
def test_parent_rejects_bad_size(content, error, monkeypatch):
    def unexpected_spawn(*args, **kwargs):
        pytest.fail("Invalid-size input should not start a worker.")

    monkeypatch.setattr(isolated.mp, "get_context", unexpected_spawn)
    with pytest.raises(error):
        isolated.IsolatedPdfParser().extract(BytesIO(content), "sender")


# Top-level functions are importable by Windows spawn workers.
def _crash_worker(sender, content, role):
    os._exit(7)


def _bad_json_worker(sender, content, role):
    try:
        sender.send_bytes(b'{"document":')
    finally:
        sender.close()


def _oversized_worker(sender, content, role):
    try:
        sender.send_bytes(b"x" * (isolated.MAX_IPC_BYTES + 1))
    except OSError:
        # The receiver may close the pipe when it sees the oversized message.
        pass
    finally:
        sender.close()


def _stall_worker(sender, content, role, *, marker):
    Path(marker).write_text("started", encoding="utf-8")
    time.sleep(60)


def _partial_frame_worker(sender, content, role, *, marker):
    # POSIX-only fault injection: length header promises 100 bytes,
    # but the worker sends only one payload byte and then stalls.
    os.write(sender.fileno(), struct.pack("!i", 100) + b"x")
    Path(marker).write_text("partial frame sent", encoding="utf-8")
    time.sleep(60)


def test_worker_crash(monkeypatch):
    monkeypatch.setattr(isolated, "_parse_worker", _crash_worker)
    with pytest.raises(RuntimeError, match="PDF worker failed"):
        isolated.IsolatedPdfParser().extract(BytesIO(b"test"), "sender")


def test_malformed_worker_result(monkeypatch):
    monkeypatch.setattr(isolated, "_parse_worker", _bad_json_worker)
    with pytest.raises(RuntimeError, match="Invalid PDF worker response"):
        isolated.IsolatedPdfParser().extract(BytesIO(b"test"), "sender")


def test_oversized_ipc_result(monkeypatch):
    monkeypatch.setattr(isolated, "_parse_worker", _oversized_worker)
    with pytest.raises(RuntimeError, match="PDF worker failed"):
        isolated.IsolatedPdfParser().extract(BytesIO(b"test"), "sender")


def test_started_worker_timeout(monkeypatch, tmp_path):
    marker = tmp_path / "started.txt"
    monkeypatch.setattr(isolated, "_parse_worker", partial(_stall_worker, marker=str(marker)))
    with pytest.raises(UnusablePdfError, match="timed out"):
        isolated.IsolatedPdfParser(timeout_seconds=5).extract(BytesIO(b"test"), "sender")
    assert marker.read_text(encoding="utf-8") == "started"


@pytest.mark.skipif(os.name != "posix", reason="Raw POSIX pipe framing; not Windows named-pipe transport")
def test_partial_ipc_frame_timeout(monkeypatch, tmp_path):
    marker = tmp_path / "partial.txt"
    monkeypatch.setattr(isolated, "_parse_worker", partial(_partial_frame_worker, marker=str(marker)))
    with pytest.raises(UnusablePdfError, match="timed out"):
        isolated.IsolatedPdfParser(timeout_seconds=5).extract(BytesIO(b"test"), "sender")
    assert marker.read_text(encoding="utf-8") == "partial frame sent"


def test_repeated_execution():
    parser = isolated.IsolatedPdfParser()
    content = _content("plain.pdf")
    expected = PdfPlumberParser().extract(BytesIO(content), "sender")
    for _ in range(3):
        assert parser.extract(BytesIO(content), "sender") == expected


# Runs in its own process: if startup blocks again, only that process is killed.
STARTUP_FAILURE_CODE = """
import multiprocessing as mp, os, sys, threading, time
from io import BytesIO
import startup_failure_worker as failing
import app.adapters.isolated_pdf as isolated

parser = isolated.IsolatedPdfParser(timeout_seconds=10)
real_worker = isolated._parse_worker
os.environ[failing.PARENT_VARIABLE] = str(os.getpid())
isolated._parse_worker = failing.worker
started = time.monotonic()
try:
    parser.extract(BytesIO(b"x" * int(sys.argv[1])), "sender")
except RuntimeError as exc:
    assert str(exc) == "PDF worker failed.", exc
else:
    raise AssertionError("startup failure was not reported")
assert time.monotonic() - started < 8, "failure was only noticed at the deadline"
assert threading.active_count() == 1 and mp.active_children() == []

del os.environ[failing.PARENT_VARIABLE]
isolated._parse_worker = real_worker
with open(sys.argv[2], "rb") as stream:
    assert parser.extract(stream, "sender").pages
print("recovered")
"""


@pytest.mark.parametrize("size", [4, 2 * 1024 * 1024], ids=["small", "2MiB"])
def test_startup_failure_is_bounded_and_recoverable(size):
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", STARTUP_FAILURE_CODE, str(size), str(FIXTURES / "plain.pdf")],
        cwd=Path(__file__).parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        output, _ = process.communicate(timeout=40)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
        process.kill()
        process.communicate()
        pytest.fail("extract() blocked after the worker failed to start")
    assert process.returncode == 0, output
    assert output.strip() == "recovered"


def test_worker_that_never_reads_large_content_times_out(monkeypatch, tmp_path):
    marker = tmp_path / "started.txt"
    monkeypatch.setattr(isolated, "_parse_worker", partial(_stall_worker, marker=str(marker)))
    started = time.monotonic()
    with pytest.raises(UnusablePdfError, match="timed out"):
        isolated.IsolatedPdfParser(timeout_seconds=5).extract(BytesIO(b"x" * MAX_PDF_BYTES), "sender")
    assert 5 <= time.monotonic() - started < 12
    assert marker.exists()


@pytest.mark.parametrize("size", [2 * 1024 * 1024, MAX_PDF_BYTES], ids=["2MiB", "limit"])
def test_large_pdf_matches_direct_extraction(size):
    # An unused trailing comment makes a valid small PDF large.
    content = _content("plain.pdf")
    trailer = content[content.rindex(b"startxref"):]
    padding = b"%" + b"x" * (size - len(content) - len(trailer) - 2) + b"\n"
    content += padding + trailer
    assert len(content) == size
    expected = PdfPlumberParser().extract(BytesIO(content), "sender")
    assert isolated.IsolatedPdfParser().extract(BytesIO(content), "sender") == expected
