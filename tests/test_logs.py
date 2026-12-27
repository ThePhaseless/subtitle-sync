import io
import json
import logging
import unittest

import logs


class Formats(unittest.TestCase):
    def line(self, formatter, level, message, **fields):
        record = logging.LogRecord("x", level, "", 0, message, None, None)
        record.fields = fields
        return formatter.format(record)

    def test_json_is_one_object_per_line(self):
        line = self.line(logs.Json(), logging.INFO, "synced", file="zażółć\n.srt", offset_ms=-1951)
        self.assertNotIn("\n", line)
        entry = json.loads(line)
        self.assertRegex(entry.pop("time"), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertEqual(entry, {"level": "INFO", "msg": "synced", "file": "zażółć\n.srt", "offset_ms": -1951})
        self.assertIn("zażółć", line)

    def test_text_is_coloured_by_level(self):
        for level, colour in ((logging.INFO, 32), (logging.WARNING, 33), (logging.ERROR, 31), (logging.DEBUG, 90)):
            with self.subTest(level):
                self.assertIn(f"\x1b[{colour}m{logging.getLevelName(level)}", self.line(logs.Text(), level, "x"))

    def test_text_keeps_control_characters_of_a_value_out(self):
        line = self.line(logs.Text(), logging.INFO, "synced", file="a\n\x1b[31m.srt")
        self.assertNotIn("\n", line)
        self.assertNotIn("\x1b[31m", line)

    def test_text_shows_worker_output_as_lines(self):
        line = self.line(logs.Text(), logging.ERROR, "worker output", output="one\n\x1b[2Jtwo\x9b\n")
        self.assertTrue(line.endswith("\n  one\n  [2Jtwo"), line)

    def test_setup(self):
        logger = logging.getLogger("subtitle-sync")
        for name, value in (("handlers", logger.handlers[:]), ("level", logger.level), ("propagate", logger.propagate)):
            self.addCleanup(setattr, logger, name, value)
        for format_, start in (("json", "{"), ("text", "\x1b"), ("", "\x1b")):
            with self.subTest(format_):
                out = io.StringIO()
                logs.setup(out, format_, "warning")
                logger.info("hidden", extra={"fields": {}})
                logger.error("shown", extra={"fields": {}})
                self.assertEqual(out.getvalue().count("\n"), 1)
                self.assertTrue(out.getvalue().startswith(start))
        logs.setup(out, None, "")
        self.assertEqual(logger.level, logging.INFO)


if __name__ == "__main__":
    unittest.main()
