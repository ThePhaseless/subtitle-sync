"""Log lines for machines (one JSON object) or for people (coloured text)."""
import json
import logging
import re
import time

COLOURS = {"DEBUG": 90, "INFO": 32, "WARNING": 33, "ERROR": 31}


class Json(logging.Formatter):
    def format(self, record):
        now = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
        return json.dumps({"time": f"{now}.{int(record.msecs):03}Z", "level": record.levelname,
                           "msg": record.getMessage(), **record.fields}, ensure_ascii=False)


class Text(logging.Formatter):
    def format(self, record):
        fields = dict(record.fields)
        output = fields.pop("output", "")
        # json.dumps, because a file name can hold line breaks and escape codes.
        values = [f"\x1b[90m{name}=\x1b[0m{json.dumps(value, ensure_ascii=False)}" for name, value in fields.items()]
        head = (f"\x1b[90m{self.formatTime(record, '%H:%M:%S')}\x1b[0m "
                f"\x1b[{COLOURS[record.levelname]}m{record.levelname:<7}\x1b[0m \x1b[1m{record.getMessage():<9}\x1b[0m")
        return " ".join([head, *values]) + "".join(
            "\n  " + re.sub(r"[\x00-\x1f\x7f-\x9f]", "", line) for line in output.split("\n") if line)


def setup(stream, format_, level):
    handler = logging.StreamHandler(stream)
    handler.setFormatter(Json() if format_ == "json" else Text())
    logger = logging.getLogger("subtitle-sync")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel((level or "INFO").upper())
