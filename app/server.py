"""Speaks LAPSE's HTTP API, because Bazarr's client for it is the caller.

Retimes a subtitle to the speech in its video, or says why it left it alone.
"""
import base64
import contextlib
import http.server
import json
import logging
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time

import logs
import srt

MAX_BODY = 20 * 1024 * 1024  # same as LAPSE
WORKER = str(pathlib.Path(__file__).with_name("worker.py"))
WORKER_TIMEOUT = 3000  # a 4K film took 1471 s; Bazarr gives up after 3600 s

LEVELS = {0: logging.INFO, 2: logging.WARNING}  # by the exit code of the worker; anything else is an error

worker_lock = threading.Lock()
log = logging.getLogger("subtitle-sync")


class ClientGone(Exception):
    pass


class Failed(Exception):
    """The subtitle was not retimed; the message is the reason. An error is a fault of this service."""

    def __init__(self, reason, level=logging.ERROR):
        super().__init__(reason)
        self.level = level


def run_worker(body, file, heartbeat):
    """Return the worker's exit code and output. Call heartbeat every second; when it raises, the worker is killed."""
    while not worker_lock.acquire(timeout=1):
        heartbeat()
    try:
        deadline = time.monotonic() + WORKER_TIMEOUT
        output_level = logging.ERROR  # of what the worker prints besides its answer
        # The worker's temporary files go into a directory made here, because a killed worker cannot remove them.
        with (tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory,
              open(f"{directory}/stderr", "w+b") as stderr,
              subprocess.Popen([sys.executable, WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                               start_new_session=True, env={**os.environ, "TMPDIR": directory}) as worker):
            try:
                while True:
                    try:
                        output, _ = worker.communicate(body, timeout=1)
                        output_level = LEVELS.get(worker.returncode, logging.ERROR)
                        return worker.returncode, output
                    except subprocess.TimeoutExpired:
                        body = None  # communicate takes the input only once
                    if time.monotonic() > deadline:
                        raise Failed("worker timeout")
                    heartbeat()
            except ClientGone:
                output_level = logging.INFO
                raise
            finally:
                # The whole group, because ffmpeg is a child of the worker.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(worker.pid, signal.SIGKILL)
                stderr.seek(0)
                if printed := stderr.read().decode(errors="replace"):
                    # Its libraries print a lot for every file, so show it only when something is wrong.
                    level = logging.DEBUG if output_level == logging.INFO else output_level
                    log.log(level, "worker output", extra={"fields": {"file": file, "output": printed}})
    finally:
        worker_lock.release()


def retime(body, request, heartbeat):
    """Return (result, new subtitle) or raise Failed. Only the known fields of the worker's answer are used."""
    try:
        raw = base64.b64decode(request.get("subtitle"), validate=True)
    except (TypeError, ValueError):
        raise Failed("invalid base64", logging.WARNING) from None
    try:
        code, output = run_worker(body, request.get("filename"), heartbeat)
    except OSError as e:
        raise Failed(f"worker not started: {e}") from None
    # These errors can quote the output, and the output must not reach a log or a response.
    unusable = Failed(f"worker exit code {code}" if code else "invalid worker output")
    try:
        answer = json.loads(output)
        why = answer.get("why")
        if why is None:
            times = [(int(start), int(end)) for start, end in answer["times"]]
            result = {"offset_ms": int(answer["offset_ms"]), "ratio": float(answer["ratio"]),
                      "parts": int(answer["parts"])}
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        raise unusable from None
    if why is not None:
        raise Failed(str(why), LEVELS.get(code, logging.ERROR))
    if code:
        raise unusable
    try:
        return result, srt.splice(raw, times)
    except ValueError as e:
        raise Failed(str(e)) from None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30  # for a client that stops in the middle of its request

    def log_message(self, *args):
        pass  # sync() logs one line per request

    def do_GET(self):
        if self.path != "/api/version":
            return self.answer(404, b'{"error": "not found"}')
        self.answer(200, b'{"version": "subtitle-sync"}')

    def do_POST(self):
        if self.path != "/api/sync":
            return self.answer(404, b'{"error": "not found"}')
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BODY:
            return self.answer(400, b'{"error": "send a json body with a Content-Length of at most 20 MB"}')
        body = self.rfile.read(length)
        if len(body) < length:
            self.close_connection = True
            return
        try:
            request = json.loads(body)
        except ValueError:
            request = None
        if not isinstance(request, dict):
            return self.answer(400, b'{"error": "send a json object"}')
        self.sync(body, request)

    def sync(self, body, request):
        began = time.monotonic()
        self.streaming = False

        def done(level, message, **fields):
            log.log(level, message, extra={"fields": {"file": request.get("filename"), **fields,
                                                      "duration_s": round(time.monotonic() - began)}})

        try:
            try:
                if not (request.get("video") and str(request.get("filename")).lower().endswith(".srt")
                        and request.get("reference") is None and request.get("sub_track") is None):
                    raise Failed("unsupported request", logging.INFO)
                result, subtitle = retime(body, request, lambda: self.send(b"\n"))
            except Failed as e:
                self.finish_stream(json.dumps({
                    "done": {"verdict": "unsure", "offset_ms": 0, "ratio": 1.0, "parts": 1, "why": str(e)},
                    "subtitle": None}).encode() + b"\n")
                return done(e.level, "failed" if e.level == logging.ERROR else "skipped", reason=str(e))
            self.finish_stream(json.dumps({
                "done": {"verdict": "solid", **result, "why": None, "reference": "transcript"},
                "subtitle": base64.b64encode(subtitle).decode()}).encode() + b"\n")
            done(logging.INFO, "synced", offset_ms=result["offset_ms"], parts=result["parts"])
        except ClientGone:
            done(logging.WARNING, "cancelled", reason="client disconnected")

    def answer(self, status, body):
        """Send a whole response that is not a stream."""
        with contextlib.suppress(OSError):  # the client left, so nobody is waiting for it
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    def send(self, data, end=b""):
        """Send data as one chunk, so that the client gets it at once."""
        try:
            if not self.streaming:
                self.streaming = True
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
            self.wfile.write(b"%x\r\n%s\r\n%s" % (len(data), data, end))
        except OSError as e:
            raise ClientGone from e

    def finish_stream(self, line):
        # In one write: Bazarr hangs up as soon as it has the line.
        self.send(line, b"0\r\n\r\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")  # a file name can hold characters that cannot be printed
    logs.setup(sys.stdout, os.environ.get("LOG_FORMAT"), os.environ.get("LOG_LEVEL"))
    http.server.ThreadingHTTPServer(("", 8080), Handler).serve_forever()
