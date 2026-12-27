import base64
import http.client
import http.server
import io
import json
import pathlib
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

import logs
import server
import srt

SUBTITLE = ("﻿1\r\n00:00:01,000 --> 00:00:02,000\r\n<i>zażółć</i>\r\n\r\n"
            "2\r\n00:00:03.000  -->  00:00:04.000\r\n42\r\n").encode()
TIMES = [[1500, 2500], [3500, 4500]]
GOOD = {"times": TIMES, "offset_ms": 500, "ratio": 1.0, "parts": 2, "pairs": 480, "share": .534}


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.started = self.tmp / "started"
        self.log = io.StringIO()
        logs.setup(self.log, "json", "INFO")
        self.service = self.serve(server.Handler)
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
        return *self.request("POST", "/api/sync", body), body

    def request(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.service.server_port, timeout=20)
        self.addCleanup(connection.close)
        connection.request(method, path, body)
        response = connection.getresponse()
        return response.status, response.read()

    def logged(self):
        """The log entries without their time, once every request has ended."""
        self.service.shutdown()
        self.service.server_close()
        entries = [json.loads(line) for line in self.log.getvalue().splitlines()]
        for entry in entries:
            del entry["time"]
        return entries

    def assert_left_alone(self, raw, why, level="ERROR", msg="failed"):
        message = json.loads(raw.strip().splitlines()[-1])
        self.assertIsNone(message["subtitle"])
        self.assertEqual(message["done"]["verdict"], "unsure")
        self.assertIn(why, message["done"]["why"])
        *before, last = self.logged()
        self.assertGreaterEqual(last.pop("duration_s"), 0)
        self.assertEqual(last, {"level": level, "msg": msg, "file": "a.pl.srt", "reason": message["done"]["why"]})
        self.assertEqual({entry["msg"] for entry in before} - {"worker output"}, set())
        return message["done"], before

    def test_retimed_and_the_text_stays(self):
        status, raw, body = self.post(audio_track=0)  # accepted and ignored
        self.assertEqual(status, 200)
        message = json.loads(raw.strip().splitlines()[-1])
        self.assertEqual(message["done"], {"verdict": "solid", "offset_ms": 500, "ratio": 1.0, "parts": 2,
                                           "why": None, "reference": "transcript"})
        out = base64.b64decode(message["subtitle"])
        self.assertEqual(srt.CUE.sub(b"", out), srt.CUE.sub(b"", SUBTITLE))
        self.assertEqual([[start, end] for start, end, _ in srt.parse(out)], TIMES)
        self.assertEqual(self.started.read_text(), body.decode())
        entry, = self.logged()
        self.assertGreaterEqual(entry.pop("duration_s"), 0)
        self.assertEqual(entry, {"level": "INFO", "msg": "synced", "file": "a.pl.srt", "offset_ms": 500, "parts": 2})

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
        self.assertNotIn("LEAKWORD", str(self.logged()))

    def test_worker_reason_is_passed_on(self):
        self.worker("""print("noise", file=sys.stderr); print('{"why": "too few matches: 12"}')""")
        done, before = self.assert_left_alone(self.post()[1], "too few matches: 12", "INFO", "skipped")
        self.assertEqual(done, {"verdict": "unsure", "offset_ms": 0, "ratio": 1.0, "parts": 1,
                                "why": "too few matches: 12"})
        self.assertEqual(before, [])  # what the worker's libraries print is only for failures

    def test_worker_warning(self):
        self.worker("""print("No such device", file=sys.stderr); print('{"why": "video unreadable"}'); sys.exit(2)""")
        _, before = self.assert_left_alone(self.post()[1], "video unreadable", "WARNING", "skipped")
        self.assertEqual(before, [{"level": "WARNING", "msg": "worker output", "file": "a.pl.srt",
                                   "output": "No such device\n"}])

    def test_unexpected_worker_error_comes_with_its_output(self):
        self.worker("""print("Traceback", file=sys.stderr); print('{"why": "KeyError: 1"}'); sys.exit(1)""")
        _, before = self.assert_left_alone(self.post()[1], "KeyError: 1")
        self.assertEqual(before, [{"level": "ERROR", "msg": "worker output", "file": "a.pl.srt",
                                   "output": "Traceback\n"}])

    def test_debug_shows_the_output_of_every_worker(self):
        logs.setup(self.log, "json", "DEBUG")
        self.worker(f"print('noise', file=sys.stderr); print({json.dumps(GOOD)!r})")
        self.post()
        self.assertEqual(self.logged()[0], {"level": "DEBUG", "msg": "worker output", "file": "a.pl.srt",
                                            "output": "noise\n"})

    def test_wrong_number_of_times(self):
        self.worker(f"print({json.dumps({**GOOD, 'times': TIMES[:1]})!r})")
        self.assert_left_alone(self.post()[1], "1 times for 2 cues")

    def test_worker_crash(self):
        self.worker(f"print({json.dumps(GOOD)!r}); sys.exit(3)")
        self.assert_left_alone(self.post()[1], "worker exit code 3")

    def test_worker_garbage(self):
        self.worker("print('[1]')")
        self.assert_left_alone(self.post()[1], "invalid worker output")

    def test_worker_timeout(self):
        self.enterContext(mock.patch.object(server, "WORKER_TIMEOUT", 2))
        name = self.tmp / "name"
        self.worker(f"import tempfile\nopen({str(name)!r}, 'w').write(tempfile.mkdtemp())\n"
                    f"print('busy', file=sys.stderr, flush=True); time.sleep(60)")
        _, before = self.assert_left_alone(self.post()[1], "worker timeout")
        self.assertEqual([(entry["level"], entry["output"]) for entry in before], [("ERROR", "busy\n")])
        left = pathlib.Path(name.read_text())  # the killed worker could not remove it
        self.assertFalse(left.exists())
        self.assertNotEqual(left.parent, pathlib.Path(tempfile.gettempdir()))

    def test_requests_that_are_not_retimed_do_not_start_the_worker(self):
        requests = {"sub_track": 0}, {"reference": "QUJD"}, {"video": None}, {"filename": "a.ass"}
        for changes in requests:
            with self.subTest(changes):
                status, raw, _ = self.post(**changes)
                message = json.loads(raw)
                self.assertEqual((status, message["done"]["verdict"], message["subtitle"]), (200, "unsure", None))
                self.assertTrue(message["done"]["why"])
        self.assertFalse(self.started.exists())
        self.assertEqual([(entry["level"], entry["msg"], entry["reason"]) for entry in self.logged()],
                         [("INFO", "skipped", "unsupported request")] * len(requests))

    def test_body_that_is_not_an_object(self):
        for body in (b"[]", b"{", b"\xff"):
            with self.subTest(body):
                self.assertEqual(self.request("POST", "/api/sync", body),
                                 (400, b'{"error": "send a json object"}'))
        self.assertFalse(self.started.exists())

    def test_get(self):
        self.assertEqual(self.request("GET", "/api/version"), (200, b'{"version": "subtitle-sync"}'))
        self.assertEqual(self.request("GET", "/")[0], 404)

    def test_bad_length(self):
        for header in ("", "Content-Length: x\r\n", "Content-Length: -1\r\n", "Content-Length: 20971521\r\n"):
            with self.subTest(header), socket.create_connection(self.service.server_address, timeout=5) as client:
                client.sendall(f"POST /api/sync HTTP/1.1\r\nHost: x\r\n{header}\r\n".encode())
                self.assertTrue(client.recv(100).startswith(b"HTTP/1.1 400 "))
        self.assertFalse(self.started.exists())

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
        entry, = self.logged()
        self.assertEqual((entry["level"], entry["msg"], entry["reason"]),
                         ("WARNING", "cancelled", "client disconnected"))

    def wait_for(self, condition, seconds):
        deadline = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), deadline, "timed out")
            time.sleep(.02)


if __name__ == "__main__":
    unittest.main()
