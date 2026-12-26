import base64
import contextlib
import http.client
import http.server
import io
import json
import os
import pathlib
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

import server
import srt

SUBTITLE = ("﻿1\r\n00:00:01,000 --> 00:00:02,000\r\n<i>zażółć</i>\r\n\r\n"
            "2\r\n00:00:03.000  -->  00:00:04.000\r\n42\r\n").encode()
TIMES = [[1500, 2500], [3500, 4500]]
GOOD = {"times": TIMES, "offset_ms": 500, "ratio": 1.0, "parts": 2, "pairs": 480, "share": .534,
        "source": "embedded track 2 (eng)"}
UNSURE = {"verdict": "unsure", "offset_ms": 7, "ratio": 1.0, "parts": 1, "why": "too few matches", "score": 3}
UNSURE_LINE = json.dumps({"done": UNSURE, "subtitle": None}).encode() + b"\n"


class FakeLapse(http.server.BaseHTTPRequestHandler):
    """Answers with server.status and server.lines, one chunk per line, and then server.end."""
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.answer(b'{"version": "lapse 2.6.1"}')

    def do_POST(self):
        self.server.bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
        if self.server.status != 200:
            return self.answer(b'{"error": "not here"}')
        self.close_connection = True
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        with contextlib.suppress(OSError):
            for line in self.server.lines:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
            self.wfile.write(self.server.end)

    def answer(self, body):
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.started = self.tmp / "started"
        self.log = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.log))
        self.lapse = self.serve(FakeLapse)
        self.lapse.status, self.lapse.lines, self.lapse.end, self.lapse.bodies = 200, [UNSURE_LINE], b"0\r\n\r\n", []
        self.service = self.serve(server.Handler)
        self.enterContext(mock.patch.dict(os.environ, LAPSE_URL=f"http://127.0.0.1:{self.lapse.server_port}/"))
        self.worker(f"print({json.dumps(GOOD)!r})")

    def serve(self, handler):
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        httpd.daemon_threads = False  # server_close then waits for the requests, and so for their log lines
        threading.Thread(target=httpd.serve_forever, args=(.01,), daemon=True).start()
        self.addCleanup(self.stop, httpd)
        return httpd

    @staticmethod
    def stop(httpd):
        httpd.shutdown()
        httpd.server_close()

    def worker(self, code):
        """Replace worker.py with a script that notes its start, keeps its input, and runs code."""
        path = self.tmp / "worker.py"
        path.write_text(f"import json, os, subprocess, sys, time\n"
                        f"open({str(self.started)!r}, 'w').write(sys.stdin.read())\n{code}\n")
        self.enterContext(mock.patch.object(server, "WORKER", str(path)))

    def post(self, **changes):
        """Return the status, the raw answer and the body that was sent."""
        body = json.dumps({"video": "/media/a b.mkv", "subtitle": base64.b64encode(SUBTITLE).decode(),
                           "filename": "a.pl.srt", "reference": None, "reference_filename": None,
                           "no_embedded": False, "audio_track": None, "sub_track": None, **changes}).encode()
        connection = http.client.HTTPConnection("127.0.0.1", self.service.server_port, timeout=20)
        self.addCleanup(connection.close)
        connection.request("POST", "/api/sync", body)
        response = connection.getresponse()
        return response.status, response.read(), body

    def logged(self):
        """The log, once every request has ended."""
        self.service.shutdown()
        self.service.server_close()
        return self.log.getvalue()

    def assert_unresolved(self, raw, why):
        message = json.loads(raw.strip().splitlines()[-1])
        self.assertIsNone(message["subtitle"])
        self.assertEqual(message["done"]["verdict"], "unsure")
        self.assertIn(why, message["done"]["why"])
        log = self.logged()
        self.assertEqual(log.count("\n"), 1)
        self.assertTrue(log.startswith('UNRESOLVED file="a.pl.srt" video="/media/a b.mkv" lapse="'), log)
        self.assertIn(why, log)
        return message["done"]

    def test_solid_passes_through_byte_for_byte(self):
        for subtitle in (b"null", b'"QUJD"'):
            with self.subTest(subtitle):
                self.lapse.lines = [b"\n", b'{"progress": 40, "phase": "Listening"}\n',
                                    b'{"done":  {"verdict": "solid", "why": null}, "subtitle": ' + subtitle + b"}\n"]
                status, raw, body = self.post()
                self.assertEqual((status, raw), (200, b"".join(self.lapse.lines)))
                self.assertEqual(self.lapse.bodies[-1], body)
        self.assertFalse(self.started.exists())
        self.assertEqual(self.logged(), 'LAPSE_SOLID file="a.pl.srt" video="/media/a b.mkv"\n' * 2)

    def test_unsure_is_retimed_and_the_text_stays(self):
        progress = b'{"progress": 40, "phase": "Listening"}\n'
        self.lapse.lines = [progress, UNSURE_LINE]
        status, raw, body = self.post()
        self.assertEqual(status, 200)
        self.assertTrue(raw.startswith(progress))
        self.assertNotIn(b"unsure", raw)
        message = json.loads(raw.strip().splitlines()[-1])
        self.assertEqual(message["done"], {"verdict": "solid", "offset_ms": 500, "ratio": 1.0, "parts": 2,
                                           "why": None, "reference": "embedded track 2 (eng)"})
        out = base64.b64decode(message["subtitle"])
        self.assertEqual(srt.CUE.sub(b"", out), srt.CUE.sub(b"", SUBTITLE))
        self.assertEqual([[start, end] for start, end, _ in srt.parse(out)], TIMES)
        self.assertEqual(self.started.read_text(), body.decode())
        self.assertRegex(self.logged(), r'^RETIMED file="a.pl.srt" video="/media/a b.mkv" '
                         r'reference="embedded track 2 \(eng\)" pairs=480 share=0.53 parts=2 seconds=\d+\n$')

    def test_transcript_never_leaves(self):
        extra = {"transcript": "LEAKWORD", "subtitle": "LEAKWORD"}
        outputs = {
            "extra fields": {**GOOD, **extra},
            "extra fields with a reason": {"why": "no match", **extra},
            "text in place of a number": {**GOOD, "offset_ms": "LEAKWORD"},
            "text in place of a time": {**GOOD, "times": [["LEAKWORD", 1], [2, 3]]},
            "not json": "LEAKWORD",
        }
        for name, output in outputs.items():
            with self.subTest(name):
                self.worker(f"print({output if isinstance(output, str) else json.dumps(output)!r})")
                self.assertNotIn(b"LEAKWORD", self.post()[1])
                self.assertNotIn("LEAKWORD", self.log.getvalue())
        self.assertNotIn("LEAKWORD", self.logged())

    def test_worker_reason_is_added_to_the_reason_of_lapse(self):
        self.worker("""print('{"why": "only 12 matching lines"}')""")
        done = self.assert_unresolved(self.post()[1], "only 12 matching lines")
        self.assertEqual(done, {**UNSURE, "why": "too few matches; only 12 matching lines"})
        self.assertIn('lapse="unsure: too few matches" why="only 12 matching lines"', self.log.getvalue())

    def test_wrong_number_of_times(self):
        self.worker(f"print({json.dumps({**GOOD, 'times': TIMES[:1]})!r})")
        self.assert_unresolved(self.post()[1], "1 times for 2 cues")

    def test_worker_crash(self):
        self.worker(f"print({json.dumps(GOOD)!r}); sys.exit(3)")
        self.assert_unresolved(self.post()[1], "the worker exited with 3")

    def test_worker_garbage(self):
        self.worker("print('[1]')")
        self.assert_unresolved(self.post()[1], "the worker gave no usable answer")

    def test_worker_timeout(self):
        self.enterContext(mock.patch.object(server, "WORKER_TIMEOUT", .5))
        name = self.tmp / "name"
        self.worker(f"import tempfile\nopen({str(name)!r}, 'w').write(tempfile.mkdtemp())\ntime.sleep(60)")
        self.assert_unresolved(self.post()[1], "the worker took longer than")
        left = pathlib.Path(name.read_text())  # the killed worker could not remove it
        self.assertFalse(left.exists())
        self.assertNotEqual(left.parent, pathlib.Path(tempfile.gettempdir()))

    def test_fallback_when_lapse_fails(self):
        failures = {
            "error line": (200, [b'{"error": "lapse exited with 1"}\n'], b"0\r\n\r\n"),
            "stream cut": (200, [b"\n"], b""),
            "cut inside a line": (200, [b'{"done": {"verd'], b""),
            "ended without a result": (200, [b"\n"], b"0\r\n\r\n"),
            "server error": (500, [], b""),
        }
        for name, (self.lapse.status, self.lapse.lines, self.lapse.end) in failures.items():
            with self.subTest(name):
                status, raw, _ = self.post()
                self.assertEqual(status, 200)
                message = json.loads(raw.strip().splitlines()[-1])
                self.assertEqual(message["done"]["verdict"], "solid")

    def test_lapse_down(self):
        self.stop(self.lapse)
        with self.subTest("the fallback runs"):
            self.assertEqual(json.loads(self.post()[1])["done"]["verdict"], "solid")
        with self.subTest("nothing to fall back to"):
            self.assertIn("LAPSE", json.loads(self.post(sub_track=1)[1])["error"])
        self.worker("""print('{"why": "no match"}')""")
        with self.subTest("the fallback fails"):
            done = json.loads(self.post()[1])["done"]
            self.assertTrue(done.pop("why").endswith("; no match"))
            self.assertEqual(done, {"verdict": "unsure", "offset_ms": 0, "ratio": 1.0, "parts": 1})
        with self.subTest("version"):
            self.assertEqual(self.get("/api/version")[0], 502)

    def test_lapse_4xx_is_passed_on(self):
        self.lapse.status = 404
        self.assertEqual(self.post()[:2], (404, b'{"error": "not here"}'))
        self.assertFalse(self.started.exists())

    def test_explicit_choices_get_the_answer_of_lapse(self):
        for changes in ({"sub_track": 0}, {"audio_track": 0}, {"reference": "QUJD"}, {"video": None},
                        {"filename": "a.ass"}):
            with self.subTest(changes):
                self.assertEqual(self.post(**changes)[1], UNSURE_LINE)
        self.assertFalse(self.started.exists())

    def get(self, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.service.server_port, timeout=20)
        self.addCleanup(connection.close)
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read()

    def test_get(self):
        self.assertEqual(self.get("/api/version"), (200, b'{"version": "lapse 2.6.1"}'))
        self.assertEqual(self.get("/")[0], 404)

    def test_bad_length(self):
        for header in ("", "Content-Length: x\r\n", "Content-Length: -1\r\n", "Content-Length: 20971521\r\n"):
            with self.subTest(header), socket.create_connection(self.service.server_address, timeout=5) as client:
                client.sendall(f"POST /api/sync HTTP/1.1\r\nHost: x\r\n{header}\r\n".encode())
                self.assertTrue(client.recv(100).startswith(b"HTTP/1.1 400 "))
        self.assertEqual(self.lapse.bodies, [])

    def open_stream(self):
        body = json.dumps({"video": "/v.mkv", "subtitle": "", "filename": "a.srt"}).encode()
        client = socket.create_connection(self.service.server_address, timeout=2)
        self.addCleanup(client.close)
        client.sendall(b"POST /api/sync HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        return client

    def test_slow_worker_and_queue_keep_the_clients_alive(self):
        self.worker(f"time.sleep(3.5); print({json.dumps(GOOD)!r})")
        first, second = self.open_stream(), self.open_stream()

        def read(client):  # a gap of 2 s raises TimeoutError
            data = b""
            while chunk := client.recv(65536):
                data += chunk
            return data

        results = []
        thread = threading.Thread(target=lambda: results.append(read(first)))
        thread.start()
        results.append(read(second))
        thread.join()
        self.assertEqual(len(results), 2)
        for data in results:
            self.assertIn(b'"done"', data)
            self.assertTrue(data.endswith(b"\r\n0\r\n\r\n"))

    def test_client_disconnect_ends_the_whole_process_group(self):
        pids = self.tmp / "pids"
        self.worker(f"child = subprocess.Popen(['sleep', '60'])\n"
                    f"open({str(pids) + '.new'!r}, 'w').write(f'{{os.getpid()}} {{child.pid}}')\n"
                    f"os.rename({str(pids) + '.new'!r}, {str(pids)!r})\ntime.sleep(60)")
        client = self.open_stream()
        self.wait_for(pids.exists, 10)
        worker, child = map(int, pids.read_text().split())
        client.close()

        def running(pid):  # a zombie has ended; who reaps it depends on the machine
            try:
                return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
            except OSError:
                return False

        self.wait_for(lambda: not running(worker) and not running(child), 3)
        self.assertIn('why="the client left"', self.logged())

    def wait_for(self, condition, seconds):
        deadline = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), deadline, "timed out")
            time.sleep(.02)


if __name__ == "__main__":
    unittest.main()
