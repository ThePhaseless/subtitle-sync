"""LAPSE's HTTP API: forwards each sync to LAPSE and retimes the subtitle itself when LAPSE is not sure."""
import base64
import contextlib
import http.client
import http.server
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

import srt

MAX_BODY = 20 * 1024 * 1024  # same as LAPSE
CONNECT_TIMEOUT = 10
# LAPSE sends a line every second. Bazarr gives up after 30 s without a byte, so give up on LAPSE before that.
READ_TIMEOUT = 25
WORKER = str(pathlib.Path(__file__).with_name("worker.py"))
WORKER_TIMEOUT = 1800

worker_lock = threading.Lock()


class ClientGone(Exception):
    pass


class Failed(Exception):
    """The subtitle was not retimed; the message is the reason."""


@contextlib.contextmanager
def lapse(method, path, body=None):
    """Send a request to LAPSE and give its response. Leaving the block hangs up, which makes LAPSE stop."""
    url = urllib.parse.urlsplit(os.environ["LAPSE_URL"])
    connection = http.client.HTTPConnection(url.netloc, timeout=CONNECT_TIMEOUT)
    try:
        connection.connect()
        connection.sock.settimeout(READ_TIMEOUT)
        connection.request(method, url.path.rstrip("/") + path, body, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            yield response
    finally:
        connection.close()


def run_worker(body, heartbeat):
    """Return the worker's exit code and output. Call heartbeat every second; when it raises, the worker is killed."""
    while not worker_lock.acquire(timeout=1):
        heartbeat()
    try:
        deadline = time.monotonic() + WORKER_TIMEOUT
        # The worker's temporary files go into a directory made here, because a killed worker cannot remove them.
        with (tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory,
              subprocess.Popen([sys.executable, WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               start_new_session=True, env={**os.environ, "TMPDIR": directory}) as worker):
            try:
                while True:
                    try:
                        output, _ = worker.communicate(body, timeout=1)
                        return worker.returncode, output
                    except subprocess.TimeoutExpired:
                        body = None  # communicate takes the input only once
                    if time.monotonic() > deadline:
                        raise Failed(f"the worker took longer than {WORKER_TIMEOUT} s")
                    heartbeat()
            finally:
                # The whole group, because ffmpeg is a child of the worker.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(worker.pid, signal.SIGKILL)
    finally:
        worker_lock.release()


def retime(body, subtitle, heartbeat):
    """Return (result, new subtitle) or raise Failed. Only the known fields of the worker's answer are used."""
    try:
        raw = base64.b64decode(subtitle, validate=True)
    except (TypeError, ValueError):
        raise Failed("the subtitle is not valid base64") from None
    try:
        code, output = run_worker(body, heartbeat)
    except OSError as e:
        raise Failed(f"the worker did not start: {e}") from None
    # These errors can quote the output, and the output must not reach a log or a response.
    unusable = Failed(f"the worker exited with {code}" if code else "the worker gave no usable answer")
    try:
        answer = json.loads(output)
        why = answer.get("why")
        if why is None:
            times = [(int(start), int(end)) for start, end in answer["times"]]
            result = {"offset_ms": int(answer["offset_ms"]), "ratio": float(answer["ratio"]),
                      "parts": int(answer["parts"]), "pairs": int(answer["pairs"]),
                      "share": float(answer["share"]), "source": str(answer["source"])}
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        raise unusable from None
    if why is not None:
        raise Failed(str(why))
    if code:
        raise unusable
    try:
        return result, srt.splice(raw, times)
    except ValueError as e:
        raise Failed(str(e)) from None


def log(event, **fields):
    print(event, *(f"{name}={json.dumps(value, ensure_ascii=False)}" for name, value in fields.items()), flush=True)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30  # for a client that stops in the middle of its request

    def log_message(self, *args):
        pass  # one line per sync is written by log()

    def do_GET(self):
        if self.path != "/api/version":
            return self.answer(404, b'{"error": "not found"}')
        try:
            with lapse("GET", self.path) as response:
                status, body = response.status, response.read()
        except (OSError, http.client.HTTPException):
            status, body = 502, b'{"error": "LAPSE is unreachable"}'
        self.answer(status, body)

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
        self.sync(body, request if isinstance(request, dict) else {})  # LAPSE answers a bad request with 400

    def sync(self, body, request):
        began = time.monotonic()
        name = {"file": request.get("filename"), "video": request.get("video")}
        self.streaming = False
        said = "no answer yet"

        def unresolved(why):
            log("UNRESOLVED", **name, lapse=said, why=why, seconds=round(time.monotonic() - began))

        try:
            line = done = refusal = None
            try:
                with lapse("POST", "/api/sync", body) as response:
                    if 400 <= response.status < 500:
                        refusal = response.status, response.read(), response.getheader("Content-Type")
                    elif response.status != 200:
                        raise http.client.HTTPException(f"HTTP {response.status}")
                    else:
                        line, message = self.forward(response)
                        done = message.get("done")
                        said = (f"{done.get('verdict')}: {done.get('why') or 'no reason given'}" if done
                                else f"error: {message['error']}")
            except (OSError, ValueError, http.client.HTTPException) as e:
                said = f"error: LAPSE failed: {e or type(e).__name__}"

            if refusal:
                said = f"error: HTTP {refusal[0]}"
                self.answer(*refusal)
                return unresolved("LAPSE refused the request")
            if done and done.get("verdict") == "solid":
                self.finish_stream(line)
                return log("LAPSE_SOLID", **name)
            if not (request.get("video") and str(request.get("filename")).lower().endswith(".srt")
                    and all(request.get(key) is None for key in ("reference", "audio_track", "sub_track"))):
                self.finish_stream(line or json.dumps({"error": said}).encode() + b"\n")
                return unresolved("only an .srt file without a chosen reference or track is retimed")

            try:
                result, subtitle = retime(body, request.get("subtitle"), lambda: self.send(b"\n"))
            except Failed as e:
                lapse_why = done.get("why") if done else said
                done = done or {"verdict": "unsure", "offset_ms": 0, "ratio": 1.0, "parts": 1}
                done["why"] = f"{lapse_why}; {e}" if lapse_why else str(e)
                self.finish_stream(json.dumps({"done": done, "subtitle": None}).encode() + b"\n")
                return unresolved(str(e))
            pairs, share, source = result.pop("pairs"), result.pop("share"), result.pop("source")
            self.finish_stream(json.dumps({
                "done": {"verdict": "solid", **result, "why": None, "reference": source},
                "subtitle": base64.b64encode(subtitle).decode()}).encode() + b"\n")
            log("RETIMED", **name, reference=source, pairs=pairs, share=round(share, 2), parts=result["parts"],
                seconds=round(time.monotonic() - began))
        except ClientGone:
            unresolved("the client left")

    def forward(self, response):
        """Pass LAPSE's lines on, up to its last one. Return that one, as it came and parsed."""
        while line := response.readline():
            if line.strip():
                message = json.loads(line)
                if not isinstance(message, dict):
                    raise ValueError("a line is not a JSON object")
                if message.get("done") or "error" in message:
                    return line, message
            self.send(line)
        raise http.client.HTTPException("the stream ended without a result")

    def answer(self, status, body, content_type="application/json"):
        """Send a whole response that is not a stream."""
        with contextlib.suppress(OSError):  # the client left, so nobody is waiting for it
            self.send_response(status)
            self.send_header("Content-Type", content_type or "application/json")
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
    if not os.environ.get("LAPSE_URL"):
        sys.exit("LAPSE_URL is not set")
    sys.stdout.reconfigure(errors="backslashreplace")  # a file name can hold characters that cannot be printed
    http.server.ThreadingHTTPServer(("", 8080), Handler).serve_forever()
